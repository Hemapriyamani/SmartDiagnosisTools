 . i dont know import os
import requests
import json
import zipfile
import time
import getpass
import sys

# Configuration
OUTPUT_DIR = 'exported_yolo_dataset'

def get_token_from_user():
    """Ask user for their Label Studio token"""
    print("\n=== Label Studio Export Tool ===")
    print("This script will export annotations from Label Studio in YOLO format.")
    
    # Get server URL
    server_url = input("Enter Label Studio server URL (default: http://localhost:8081): ")
    if not server_url:
        server_url = "http://localhost:8081"
    
    # Get API token
    print("\nTo find your API token:")
    print("1. Log in to Label Studio")
    print("2. Click on your profile icon in the top right")
    print("3. Select 'Account & Settings'")
    print("4. Copy the API key shown there")
    
    token = getpass.getpass("\nEnter your Label Studio API token: ")
    
    return server_url, token

def export_from_label_studio(server_url, token):
    """Export annotations from Label Studio in YOLO format"""
    
    api_headers = {
        'Authorization': f'Token {token}',
        'Content-Type': 'application/json'
    }
    
    # Step 1: Test connection
    print("\nTesting connection to Label Studio...")
    try:
        response = requests.get(f"{server_url}/api/version", headers=api_headers)
        if response.status_code == 401:
            print("Authentication failed. Please check your API token.")
            return False
        elif response.status_code != 200:
            print(f"Connection failed. Status code: {response.status_code}")
            print(f"Response: {response.text}")
            return False
        
        print(f"Connected to Label Studio version: {response.json().get('release', 'unknown')}")
    except requests.exceptions.RequestException as e:
        print(f"Connection error: {e}")
        return False
    
    # Step 2: List projects
    print("\nFetching projects...")
    try:
        response = requests.get(f"{server_url}/api/projects", headers=api_headers)
        response.raise_for_status()
        projects = response.json()
        
        if not projects:
            print("No projects found. Please create a project in Label Studio first.")
            return False
        
        print(f"Found {len(projects)} projects:")
        for i, project in enumerate(projects):
            print(f"{i+1}. {project['title']} (ID: {project['id']})")
        
        # Let user select a project
        while True:
            try:
                selection = int(input("\nEnter the number of the project to export (1, 2, etc.): "))
                if 1 <= selection <= len(projects):
                    break
                print(f"Please enter a number between 1 and {len(projects)}")
            except ValueError:
                print("Please enter a valid number")
        
        project = projects[selection-1]
        project_id = project['id']
        print(f"\nSelected project: {project['title']} (ID: {project_id})")
        
    except requests.exceptions.RequestException as e:
        print(f"Error fetching projects: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Status code: {e.response.status_code}")
            print(f"Response: {e.response.text}")
        return False
    
    # Step 3: Create export
    print("\nCreating YOLO export...")
    try:
        export_payload = {
            "title": "YOLO Export",
            "exporter": "YOLO",
            "download_resources": True,
            "task_filter_options": {
                "view": "all",
                "skipped": "false"
            }
        }
        
        response = requests.post(
            f"{server_url}/api/projects/{project_id}/exports",
            headers=api_headers,
            json=export_payload
        )
        response.raise_for_status()
        export_id = response.json().get('id')
        print(f"Created export with ID: {export_id}")
        
    except requests.exceptions.RequestException as e:
        print(f"Error creating export: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Status code: {e.response.status_code}")
            print(f"Response: {e.response.text}")
        return False
    
    # Step 4: Wait for export to complete
    print("\nWaiting for export to complete...")
    max_attempts = 30
    attempts = 0
    
    while attempts < max_attempts:
        try:
            response = requests.get(
                f"{server_url}/api/projects/{project_id}/exports/{export_id}",
                headers=api_headers
            )
            response.raise_for_status()
            status = response.json().get('status')
            
            if status == 'completed':
                print("Export completed successfully!")
                break
            
            print(f"Export status: {status}. Waiting...")
            time.sleep(2)
            attempts += 1
            
        except requests.exceptions.RequestException as e:
            print(f"Error checking export status: {e}")
            return False
    
    if attempts >= max_attempts:
        print("Export timed out. Please check Label Studio manually.")
        return False
    
    # Step 5: Download export
    print("\nDownloading export...")
    try:
        response = requests.get(
            f"{server_url}/api/projects/{project_id}/exports/{export_id}/download",
            headers=api_headers,
            stream=True
        )
        response.raise_for_status()
        
        # Create export filename
        export_filename = f"label_studio_export_{project_id}.zip"
        
        # Save the file
        with open(export_filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        print(f"Downloaded export to {export_filename}")
        
    except requests.exceptions.RequestException as e:
        print(f"Error downloading export: {e}")
        return False
    
    # Step 6: Extract the zip file
    print(f"\nExtracting files to {OUTPUT_DIR}...")
    try:
        if os.path.exists(export_filename) and zipfile.is_zipfile(export_filename):
            # Create output directory if it doesn't exist
            if not os.path.exists(OUTPUT_DIR):
                os.makedirs(OUTPUT_DIR)
            
            # Extract the zip file
            with zipfile.ZipFile(export_filename, 'r') as zip_ref:
                zip_ref.extractall(OUTPUT_DIR)
                
            # Check what was extracted
            print("\nExport summary:")
            
            # Check for images
            images_dir = os.path.join(OUTPUT_DIR, 'images')
            if os.path.exists(images_dir):
                image_count = len([f for f in os.listdir(images_dir) if os.path.isfile(os.path.join(images_dir, f))])
                print(f"- Images: {image_count} files in {images_dir}")
            else:
                print("- No images directory found")
            
            # Check for labels
            labels_dir = os.path.join(OUTPUT_DIR, 'labels')
            if os.path.exists(labels_dir):
                label_count = len([f for f in os.listdir(labels_dir) if os.path.isfile(os.path.join(labels_dir, f))])
                print(f"- Labels: {label_count} files in {labels_dir}")
            else:
                print("- No labels directory found")
            
            # Check for classes file
            classes_file = os.path.join(OUTPUT_DIR, 'classes.txt')
            if os.path.exists(classes_file):
                with open(classes_file, 'r') as f:
                    classes = f.read().splitlines()
                print(f"- Classes: {len(classes)} classes defined ({', '.join(classes)})")
            else:
                print("- No classes.txt file found")
                
            print("\nExport completed successfully!")
            
            # Show next steps
            print("\nNext steps:")
            print(f"1. Check the exported files in the '{OUTPUT_DIR}' directory")
            print("2. Use the following command to run detection on the exported images:")
            print(f"   python ac_detection.py --dir {OUTPUT_DIR}/images --output detected_output")
            
            return True
        else:
            print(f"Error: {export_filename} is not a valid zip file")
            return False
            
    except Exception as e:
        print(f"Error extracting files: {e}")
        return False

if __name__ == "__main__":
    server_url, token = get_token_from_user()
    export_from_label_studio(server_url, token) 